//! Sets up a map of another Source game for Empires: a side for each team, flags between them,
//! and none of the objects only the other game knows.

use std::collections::BTreeSet;

use glam::DVec3;

use crate::empires_rules::CheckContext;
use crate::foreign_commander::{Field, find_field};
use crate::foreign_match::{Tickets, cover, flag_names, mood, tickets};
use crate::foreign_sides::{Sides, find_sides};
use crate::geometry::Aabb;
use crate::lightmap_smooth::{
    MAX_SOURCE_LUXELS_PER_FACE, face_axis_spans, min_safe_lightmap_scale,
};
use crate::model::{Block, Entity, Map, format_origin};
use crate::playtest_bvh::PlaytestWorld;
use crate::walk_area::{WalkArea, headroom};

/// What [`set_up_for_empires`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ForeignSetup {
    /// The starts of both teams come from the map itself.
    pub own_team_starts: bool,
    /// Starts for the Northern Faction and the Brenodi Empire.
    pub starts: [usize; 2],
    pub flags: usize,
    /// Pieces of cover on open ground.
    pub cover: usize,
    /// Resource points of each team, on maps that are large enough for a commander.
    pub commander: Option<usize>,
    pub removed_objects: usize,
}

/// Classes that start with this belong to the rules of another game.
const OTHER_GAMES: &[&str] = &[
    "ai_",
    "ammo_",
    "asw_",
    "chicken",
    "cs_",
    "dod_",
    "entity_spawn_",
    "func_bomb_target",
    "func_buyzone",
    "func_capturezone",
    "func_hostage_rescue",
    "func_nav_",
    "func_regenerate",
    "func_respawnroom",
    "func_upgradestation",
    "game_player_equip",
    "game_weapon_manager",
    "gmod_",
    "hostage_entity",
    "info_hint",
    "info_node",
    "info_player_",
    "info_survivor_",
    "info_zombie_",
    "item_",
    "lua_run",
    "npc_",
    "player_",
    "point_servercommand",
    "team_",
    "tf_",
    "trigger_capture_area",
    "ttt_",
    "weapon_",
    "zombie_",
];

const FLAG_ZONE_HU: f64 = 256.0;
const FLAGPOLE_HU: f64 = 400.0;

/// `true` if nothing in the map is made for Empires but it has starts or rules of another game.
pub fn is_from_another_game(map: &Map) -> bool {
    let mut classes = map.entities.iter().map(|e| e.classname.trim());
    let empires = |class: &str| class.len() > 4 && class[..4].eq_ignore_ascii_case("emp_");
    !map.entities.is_empty() && !classes.any(|class| class.is_char_boundary(4) && empires(class))
}

/// Turns `map` into an infantry map with flags. `knows` tells which classes Empires has.
/// `build_up` makes more of it: a full match with more flags, cover, sound and, where there is
/// enough room, commanders.
pub fn set_up_for_empires(
    map: &mut Map,
    ctx: &CheckContext,
    knows: impl Fn(&str) -> bool,
    build_up: bool,
) -> ForeignSetup {
    let phy_hulls = &ctx.model_phy_hulls;
    let original = map.clone();
    let mut setup = ForeignSetup {
        removed_objects: remove_objects_of_other_games(map, knows),
        ..ForeignSetup::default()
    };
    free_doors(map);
    let world = PlaytestWorld::build(&without_doors(map), phy_hulls, &BTreeSet::new());
    let found = find_sides(&original, |seeds| {
        let area = WalkArea::explore(&world, seeds, &places_that_hurt(map), &ladders(map));
        // Nobody may start inside a door that is still closed.
        area.with_even_floor(&PlaytestWorld::build(map, phy_hulls, &BTreeSet::new()))
    });
    if let Some((area, mut sides)) = found {
        setup.own_team_starts = sides.from_map;
        let field = build_up.then(|| find_field(map, &world, &area, ctx));
        if let Some(field) = field.flatten() {
            setup.commander = Some(field.nodes_per_team);
            map.entities.push(commander_rules(&world, &area, &field));
            map.entities
                .push(camera(&world, area.places[field.bases[0]]));
            map.entities.extend(field.entities);
        } else {
            if build_up {
                sides.add_side_flags(&area);
            }
            setup.flags = sides.flags.len();
            setup.starts = sides.starts.each_ref().map(Vec::len);
            let objects = team_objects(&world, &area, &sides, build_up);
            if build_up {
                let taken: Vec<DVec3> = objects.iter().filter_map(Entity::origin).collect();
                let cover = cover(&world, &area, &sides, &taken);
                setup.cover = cover.len();
                map.entities.extend(cover);
            }
            map.entities.extend(objects);
        }
        if build_up {
            let mood = mood(map, &world, &area);
            map.entities.extend(mood);
        }
    }
    fit_light_of_large_faces(map);
    let world = map.world_properties.entry("skyname".to_owned());
    world.or_insert_with(|| "sky_day01_01".to_owned());
    setup
}

/// Faces of old maps are larger than the light map of a face can be.
fn fit_light_of_large_faces(map: &mut Map) {
    let own = map.entities.iter_mut().flat_map(|e| &mut e.blocks);
    for block in map.blocks.iter_mut().chain(own) {
        let Ok(shape) = block.reconstruct() else {
            continue;
        };
        for side in shape.faces {
            let face = &mut block.faces[side.face_index];
            let (u, v) = face_axis_spans(face, &side.vertices);
            let widest = u.max(v) / f64::from(face.lightmap_scale.max(1)) + 1.0;
            if widest > MAX_SOURCE_LUXELS_PER_FACE {
                face.lightmap_scale = min_safe_lightmap_scale(u, v, face.lightmap_scale);
            }
        }
    }
}

/// The map as it is once all doors are open and everything that breaks is broken.
fn without_doors(map: &Map) -> Map {
    let mut open = map.clone();
    open.entities.retain(|e| {
        let class = e.classname.to_ascii_lowercase();
        !(class.contains("door")
            || class.contains("breakable")
            || class.contains("physbox")
            || class.starts_with("prop_physics"))
    });
    // Nobody gets through the sky either.
    for face in open.blocks.iter_mut().flat_map(|b| &mut b.faces) {
        if face.material.to_ascii_lowercase().contains("toolsskybox") {
            face.material = "TOOLS/TOOLSNODRAW".to_owned();
        }
    }
    open
}

fn ladders(map: &Map) -> Vec<Aabb> {
    let is_ladder = |b: &&Block| {
        let mut names = b.faces.iter().map(|f| f.material.to_ascii_lowercase());
        names.any(|name| name.contains("ladder"))
    };
    let own = map.entities.iter().flat_map(|e| {
        let whole = e.classname.to_ascii_lowercase().contains("ladder");
        e.blocks.iter().filter(move |b| whole || is_ladder(b))
    });
    let all = map.blocks.iter().filter(is_ladder).chain(own);
    all.filter_map(|b| Some(b.reconstruct().ok()?.bounds))
        .collect()
}

fn places_that_hurt(map: &Map) -> Vec<Aabb> {
    let hurting = map.entities.iter().filter(|e| {
        let class = e.classname.to_ascii_lowercase();
        class == "trigger_hurt" || class == "trigger_teleport"
    });
    let blocks = hurting.flat_map(|e| &e.blocks);
    blocks
        .filter_map(|b| Some(b.reconstruct().ok()?.bounds))
        .collect()
}

/// The picture players see before they choose a team.
fn camera(world: &PlaytestWorld, place: DVec3) -> Entity {
    let room = headroom(world, place, 640.0);
    let camera = Entity::point("map_overview", "emp_info_map_overview");
    let camera = at(camera, place + DVec3::Z * (room - 24.0).max(48.0), 0.0);
    camera.with_property("angles", "25 0 0")
}

fn commander_rules(world: &PlaytestWorld, area: &WalkArea, field: &Field) -> Entity {
    let place = area.places[field.bases[0]];
    let height = headroom(world, place, 512.0) - 32.0;
    let rules = Entity::point("empires_rules", "emp_info_params");
    let mut rules = at(rules, place + DVec3::Z * height, 0.0);
    for (key, value) in [
        ("AllowedTeams", "0"),
        ("Skin", "0"),
        ("AutoResearch", "0"),
        ("NFReinf", "250"),
        ("ImpReinf", "250"),
        ("NFRes", "400"),
        ("ImpRes", "400"),
    ] {
        rules = rules.with_property(key, value);
    }
    rules
}

fn team_objects(
    world: &PlaytestWorld,
    area: &WalkArea,
    sides: &Sides,
    build_up: bool,
) -> Vec<Entity> {
    let tickets = if build_up {
        tickets(sides)
    } else {
        Tickets {
            start: 100,
            per_flag: 0.0,
        }
    };
    let names = if build_up {
        flag_names(world, area, sides)
    } else {
        Vec::new()
    };
    let mut out = Vec::new();
    let teams = [
        ("nf", "emp_info_player_nf", "NF"),
        ("imp", "emp_info_player_imp", "Imperial"),
    ];
    for ((short, class, folder), starts) in teams.iter().zip(&sides.starts) {
        for (i, (place, yaw)) in starts.iter().enumerate() {
            let start = Entity::point(format!("{short}_start_{}", i + 1), *class);
            out.push(at(start, *place + DVec3::Z * 2.0, *yaw).with_property("spawnEnabled", "1"));
        }
        for (kind, place) in ["ammo", "health"]
            .iter()
            .zip(&sides.crates_of(area, starts))
        {
            let id = format!("{short}_{kind}_crate");
            let model = format!("models/{folder}/Props/{short}_crate{kind}.mdl");
            let crate_ = Entity::point(id, format!("emp_{short}_{kind}_crate"));
            out.push(at(crate_, *place, 0.0).with_property("model", model));
        }
    }
    for (i, flag) in sides.flags.iter().enumerate() {
        let number = (i + 1).to_string();
        let starts = flag_starts(area, flag.place, flag.towards_nf);
        for (class, short, spots) in [
            ("emp_info_player_nf", "nf", &starts[0]),
            ("emp_info_player_imp", "imp", &starts[1]),
        ] {
            for (k, (place, yaw)) in spots.iter().enumerate() {
                let start = Entity::point(format!("flag_{number}_{short}_{}", k + 1), class);
                let start = at(start, *place + DVec3::Z * 2.0, *yaw);
                out.push(start.with_property("pointNumber", number.as_str()));
            }
        }
        let place = area.places[flag.place];
        let name = names.get(i).cloned();
        let name = name.unwrap_or_else(|| format!("Flag {number}"));
        out.extend(flag_zone(
            place,
            &number,
            flag.owner,
            &name,
            tickets.per_flag,
        ));
        out.push(flag_model(world, place, &number));
    }
    let middle = sides.middle(area);
    out.push(camera(world, middle));
    let start = tickets.start.to_string();
    let mut rules = at(
        Entity::point("empires_rules", "emp_info_params"),
        middle,
        0.0,
    );
    for (key, value) in [
        ("NFRes", "0"),
        ("ImpRes", "0"),
        ("NFReinf", start.as_str()),
        ("ImpReinf", start.as_str()),
        ("AutoResearch", "1"),
        ("Skin", "0"),
        ("eng_restrict_NF", "1"),
        ("eng_restrict_Imp", "1"),
        ("turretRestrict", "3"),
    ] {
        rules = rules.with_property(key, value);
    }
    out.push(rules);
    out
}

fn at(entity: Entity, place: DVec3, yaw: f64) -> Entity {
    entity
        .with_property("origin", format_origin(place))
        .with_property("angles", format!("0 {} 0", yaw.round()))
}

/// Starts next to a flag, on the side of the own base; they count once the team has the flag.
fn flag_starts(area: &WalkArea, flag: usize, towards_nf: DVec3) -> [Vec<(DVec3, f64)>; 2] {
    let middle = area.places[flag];
    let mut near = area.even_places();
    near.retain(|p| {
        let offset = *p - middle;
        (140.0..700.0).contains(&offset.length()) && offset.z.abs() < 48.0
    });
    [towards_nf, -towards_nf].map(|side| {
        let mut spots = near.clone();
        let score = |p: &DVec3| (*p - middle).length() - 1.5 * (*p - middle).dot(side);
        spots.sort_by(|a, b| score(a).total_cmp(&score(b)));
        spots.truncate(4);
        let turned = |p: DVec3| (p, (middle - p).truncate().to_angle().to_degrees());
        spots.into_iter().map(turned).collect()
    })
}

fn flag_zone(
    place: DVec3,
    number: &str,
    owner: &str,
    name: &str,
    per_second: f64,
) -> Option<Entity> {
    let taken = per_second.to_string();
    let half = FLAG_ZONE_HU * 0.5;
    let zone = Block::from_aabb(
        format!("flag_{number}_zone_block"),
        place + DVec3::new(-half, -half, -8.0),
        place + DVec3::new(half, half, 128.0),
        "TOOLS/TOOLSNODRAW",
    )
    .ok()?;
    let mut flag = Entity::brush(format!("flag_{number}_zone"), "emp_cap_point", vec![zone]);
    flag = at(flag, place + DVec3::Z * 64.0, 0.0);
    for (key, value) in [
        ("pointNumber", number),
        ("teamOwner", owner),
        ("timeToCap", "8"),
        ("timeToNeutral", "8"),
        ("playersRequiredNF", "1"),
        ("playersRequiredImp", "1"),
        ("canNFCap", "1"),
        ("canImpCap", "1"),
        ("linearMap", "0"),
        ("resToGiveNF", "0"),
        ("resToGiveImp", "0"),
        ("reinfToTakeNF", taken.as_str()),
        ("reinfToTakeImp", taken.as_str()),
    ] {
        flag = flag.with_property(key, value);
    }
    Some(flag.with_property("locationName", name))
}

/// A flagpole, or a flag that hangs from the ceiling where a pole does not fit.
fn flag_model(world: &PlaytestWorld, place: DVec3, number: &str) -> Entity {
    let room = headroom(world, place, FLAGPOLE_HU);
    let (names, height) = if room >= FLAGPOLE_HU {
        (
            ["flagpole01_neutral", "flagpole01_nf", "flagpole01_imp"],
            0.0,
        )
    } else {
        (["flag2b_nuetral", "flag2b_nf", "flag2b_imp"], room - 2.0)
    };
    let flag = Entity::point(format!("flag_{number}_model"), "emp_cap_model");
    let mut flag = at(flag, place + DVec3::Z * height, 0.0);
    for (key, name) in ["model", "model2", "model3"].iter().zip(names) {
        flag = flag.with_property(*key, format!("models/common/props_system/{name}.mdl"));
    }
    flag.with_property("pointNumber", number)
        .with_property("VisibleOnMap", "1")
}

/// Doors whose switch belonged to the other game open for everybody who touches them.
fn free_doors(map: &mut Map) {
    const USE_OPENS: i64 = 256;
    const TOUCH_OPENS: i64 = 1024;
    let own = |e: &Entity| {
        let goal = e
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("target"));
        let goal = goal.map(|(_, v)| v.clone());
        e.connections
            .iter()
            .map(|c| c.target.clone())
            .chain(goal)
            .collect::<Vec<_>>()
    };
    let used: Vec<String> = map.entities.iter().flat_map(own).collect();
    let is_used = |name: &str| {
        used.iter().any(|u| {
            let u = u.trim().to_ascii_lowercase();
            u.strip_suffix('*')
                .map_or(u == name, |start| name.starts_with(start))
        })
    };
    for e in &mut map.entities {
        let class = e.classname.to_ascii_lowercase();
        if !matches!(class.as_str(), "func_door" | "func_door_rotating")
            || target_name(e).is_none_or(|name| is_used(&name))
        {
            continue;
        }
        let flags = e.properties.entry("spawnflags".to_owned()).or_default();
        let set = flags.trim().parse::<i64>().unwrap_or(0);
        if set & (USE_OPENS | TOUCH_OPENS) == 0 {
            *flags = (set | TOUCH_OPENS).to_string();
        }
    }
}

/// Removes objects Empires does not have. Walls among them stay as plain walls.
fn remove_objects_of_other_games(map: &mut Map, knows: impl Fn(&str) -> bool) -> usize {
    let before = map.entities.len();
    let mut gone: BTreeSet<String> = BTreeSet::new();
    map.entities.retain_mut(|e| {
        let class = e.classname.trim().to_ascii_lowercase();
        let other = OTHER_GAMES.iter().any(|start| class.starts_with(start));
        if !other && knows(&class) {
            return true;
        }
        let shown = |b: &Block| b.faces.iter().any(|f| !is_hidden(&f.material));
        if !other && e.blocks.iter().any(shown) {
            e.classname = "func_brush".to_owned();
            return true;
        }
        gone.extend(target_name(e));
        false
    });
    let left: BTreeSet<String> = map.entities.iter().filter_map(target_name).collect();
    for e in &mut map.entities {
        e.connections.retain(|c| {
            let target = c.target.trim().to_ascii_lowercase();
            left.contains(&target) || !gone.contains(&target)
        });
    }
    before - map.entities.len()
}

fn target_name(e: &Entity) -> Option<String> {
    let mut names = e.properties.iter();
    let name = names.find(|(k, _)| k.eq_ignore_ascii_case("targetname"))?.1;
    Some(name.trim().to_ascii_lowercase()).filter(|n| !n.is_empty())
}

fn is_hidden(material: &str) -> bool {
    let name = material.to_ascii_lowercase().replace('\\', "/");
    name.starts_with("tools/")
}
