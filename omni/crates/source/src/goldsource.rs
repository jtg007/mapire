//! Maps of Half-Life, its mods such as Counter-Strike 1.6, and Quake, as a map for Source.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use glam::DVec3;
use omni_map::{Block, Entity, Face, Map, UvAxis};

use crate::bsp_decompile::{BspDecompileStats, DecompileOutput};
use crate::bsp_decompile_pak::BspMaterialResolver;
use crate::convex_cell::area;
use crate::goldsource_level::{LAVA, Level, SKY, SLIME, TextureLook, WATER};
use crate::goldsource_objects::{connect, is_counter_strike, translate};
use crate::goldsource_solids::{SideLook, Solid, solids_of};
use crate::goldsource_textures::Pictures;
use crate::old_textures::{OldTextures, Surface};
use crate::vpk::AssetError;

const NODRAW: &str = "TOOLS/TOOLSNODRAW";
const SKYBOX: &str = "TOOLS/TOOLSSKYBOX";
const TRIGGER: &str = "TOOLS/TOOLSTRIGGER";
const LADDER: &str = "TOOLS/TOOLSINVISIBLELADDER";
const WATER_LOOK: &str = "nature/water_canals03";
const MOST_LAMPS: usize = 300;

struct Builder<'a> {
    level: &'a Level<'a>,
    /// Material and how much larger its picture is than the old one, by texture.
    materials: Vec<(String, [f64; 2])>,
    textures: OldTextures,
    blocks: usize,
}

pub(crate) fn restore(path: &Path, data: &[u8]) -> Result<DecompileOutput, AssetError> {
    let level = Level::read(data)?;
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("map");
    let get = |keys: &[(String, String)], key: &str| {
        let found = keys.iter().find(|(k, _)| k.eq_ignore_ascii_case(key));
        found.map(|(_, v)| v.clone())
    };
    let world = level.objects.first();
    let of_world = |key: &str| world.and_then(|w| get(w, key));
    let pictures = Pictures::new(path, &of_world("wad").unwrap_or_default(), level.is_quake);
    let mut builder = Builder::new(&level, name, &pictures);
    let mut map = Map::new();
    map.vmf_extra.world_id = Some(1);
    for (key, value) in [("classname", "worldspawn"), ("mapversion", "1")] {
        map.world_properties
            .insert(key.to_owned(), value.to_owned());
    }
    if !level.is_quake {
        let sky = of_world("skyname").unwrap_or_else(|| "desert".to_owned());
        map.world_properties.insert("skyname".to_owned(), sky);
    }

    let (mut hurting, mut open_sky) = (Vec::new(), false);
    for solid in solids_of(&level, 0) {
        let Some(block) = builder.block(&solid) else {
            continue;
        };
        if matches!(solid.contents, SLIME | LAVA) {
            hurting.push(trigger(block.clone(), "trigger_hurt", solid.contents));
        }
        open_sky |= solid.contents == SKY;
        map.blocks.push(block);
    }
    let mut stats = BspDecompileStats {
        bsp_version: if level.is_quake { 29 } else { 30 },
        world_brushes: map.blocks.len(),
        ..BspDecompileStats::default()
    };

    let classes = level.objects.iter().filter_map(|o| get(o, "classname"));
    let classes: BTreeSet<String> = classes.map(|c| c.to_ascii_lowercase()).collect();
    let counter_strike = !level.is_quake && is_counter_strike(name, &classes);
    for (i, keys) in level.objects.iter().enumerate().skip(1) {
        let Some(mut entity) = translate(i, keys, counter_strike, level.scale) else {
            continue;
        };
        let model = entity
            .properties
            .get("model")
            .and_then(|m| m.strip_prefix('*'));
        if let Some(number) = model
            .and_then(|m| m.parse::<usize>().ok())
            .filter(|n| *n > 0)
        {
            entity.properties.remove("model");
            entity.blocks = builder.blocks_of(&entity, number);
            if entity.blocks.is_empty() {
                continue;
            }
            stats.entity_brushes += entity.blocks.len();
        } else if entity.classname.starts_with("func_") || entity.classname.starts_with("trigger_")
        {
            continue;
        }
        if entity.classname == "func_ladder" {
            entity.classname = "func_detail".to_owned();
            entity.properties.clear();
        }
        map.entities.push(entity);
    }
    connect(&mut map.entities);
    map.entities
        .extend(hurting.into_iter().enumerate().map(|(i, mut e)| {
            e.id = format!("old_hurt_{i}");
            e
        }));
    map.entities.extend(builder.lamps());
    let has_sun = map
        .entities
        .iter()
        .any(|e| e.classname == "light_environment");
    if open_sky && !has_sun {
        map.entities.push(sun());
    }
    let mut warnings = Vec::new();
    let absent = builder.textures.looks.len();
    if absent > 0 {
        warnings.push(format!(
            "{absent} texture(s) lie in .wad files that are missing; put them next to the map to get the real ones."
        ));
    }
    stats.entities = map.entities.len();
    let files = builder.textures.files;
    Ok(DecompileOutput {
        map,
        stats,
        warnings,
        resolver: BspMaterialResolver::new(&BTreeMap::new(), false),
        pakfile: files,
        material_looks: builder.textures.looks,
    })
}

/// Old games lit places below the open sky with lamps nobody saw, or not at all.
pub(crate) fn sun() -> Entity {
    Entity::point("old_sun", "light_environment")
        .with_property("origin", "0 0 0")
        .with_property("angles", "-50 40 0")
        .with_property("pitch", "-50")
        .with_property("_light", "255 244 225 220")
        .with_property("_lightHDR", "-1 -1 -1 1")
        .with_property("_ambient", "205 218 255 80")
        .with_property("_ambientHDR", "-1 -1 -1 1")
}

fn trigger(mut block: Block, class: &str, contents: i32) -> Entity {
    block.id.push_str("_hurt");
    for face in &mut block.faces {
        face.material = TRIGGER.to_owned();
    }
    let damage = if contents == LAVA { "60" } else { "10" };
    let kind = if contents == LAVA { "8" } else { "1048576" };
    let hurt = Entity::brush(String::new(), class, vec![block]);
    hurt.with_property("damage", damage)
        .with_property("damagetype", kind)
        .with_property("spawnflags", "1")
}

/// The material for textures that mean something instead of being seen.
fn tool_material(name: &str) -> Option<&'static str> {
    match name {
        "aaatrigger" | "trigger" => Some(TRIGGER),
        "sky" => Some(SKYBOX),
        _ if name.starts_with("sky") => Some(SKYBOX),
        "" | "null" | "origin" | "clip" | "hint" | "skip" | "nodraw" | "bevel" | "solidhint"
        | "black_hidden" | "contentwater" => Some(NODRAW),
        _ => None,
    }
}

impl<'a> Builder<'a> {
    fn new(level: &'a Level<'a>, map: &str, pictures: &Pictures) -> Self {
        let mut textures = OldTextures::default();
        let mut materials = Vec::new();
        for texture in &level.textures {
            let name = texture.name.as_str();
            let liquid = name.starts_with(['!', '*']);
            let is_water = liquid
                && !["lava", "slime", "tele", "toxi"]
                    .iter()
                    .any(|w| name.contains(w));
            let material = if let Some(tool) = tool_material(name) {
                tool.to_owned()
            } else if is_water {
                WATER_LOOK.to_owned()
            } else {
                let holes = name.starts_with('{');
                let surface = match (liquid, holes) {
                    (true, _) => Surface::Liquid,
                    (_, true) => Surface::Holes,
                    _ => Surface::Wall,
                };
                let picture = pictures.find(texture, holes);
                let own = picture.and_then(|p| textures.add(map, name, &p, surface));
                own.unwrap_or_else(|| textures.missing(name, texture.size))
            };
            let growth = textures.growth(&material, texture.size);
            materials.push((material, growth));
        }
        Self {
            level,
            materials,
            textures,
            blocks: 0,
        }
    }

    fn face(&self, plane: omni_map::Plane, look: SideLook, contents: i32) -> Face {
        let bare = match contents {
            SKY => SKYBOX,
            WATER if look == SideLook::Bare => WATER_LOOK,
            _ => NODRAW,
        };
        let look = match look {
            SideLook::Look(i) if contents != SKY => self.level.looks.get(i),
            _ => None,
        };
        let material = look.and_then(|look| self.materials.get(look.texture));
        let (Some(look), Some((material, growth))) = (look, material) else {
            return Face::new(plane, bare);
        };
        let mut face = Face::new(plane, material.clone());
        if !material.starts_with("TOOLS/") && material != WATER_LOOK {
            [face.u_axis, face.v_axis] = axes(look, *growth);
        }
        face
    }

    fn block(&mut self, solid: &Solid) -> Option<Block> {
        let sides = solid.sides.iter();
        let faces = sides.map(|(plane, look)| self.face(*plane, *look, solid.contents));
        let block = Block {
            id: format!("w_{}", self.blocks + 1),
            name: None,
            faces: faces.collect(),
            visgroup_ids: Vec::new(),
            vmf_solid_id: None,
            editor_meta: None,
        };
        block.reconstruct().ok()?;
        self.blocks += 1;
        Some(block)
    }

    /// The blocks of an object, in its place and with its way to show them.
    fn blocks_of(&mut self, entity: &Entity, number: usize) -> Vec<Block> {
        let solids = solids_of(self.level, number);
        let mut blocks: Vec<Block> = solids.iter().filter_map(|s| self.block(s)).collect();
        let whole = if entity.classname.starts_with("trigger_") {
            Some(TRIGGER)
        } else if entity.classname == "func_ladder" {
            Some(LADDER)
        } else {
            None
        };
        let key = |key: &str| {
            entity
                .properties
                .get(key)
                .and_then(|v| v.parse::<f64>().ok())
        };
        let mode = key("rendermode").unwrap_or(0.0) as u32;
        let alpha = key("renderamt").unwrap_or(255.0) / 255.0;
        for block in &mut blocks {
            if let Some(origin) = entity.origin() {
                block.translate(origin);
            }
            for face in &mut block.faces {
                if let Some(material) = whole {
                    face.material = material.to_owned();
                } else if matches!(mode, 1 | 2 | 5) && alpha <= 0.0 {
                    face.material = NODRAW.to_owned();
                } else if matches!(mode, 1 | 2 | 5) && alpha < 0.99 {
                    let glass = self.textures.see_through(&face.material, alpha);
                    face.material = glass.unwrap_or_else(|| face.material.clone());
                }
            }
        }
        blocks
    }

    /// Which textures shine by themselves: by their name, or because every surface with them was
    /// as bright as it gets.
    fn shining(&self) -> Vec<bool> {
        let mut light: Vec<(f64, f64)> = vec![(0.0, 0.0); self.level.textures.len()];
        for surface in self.level.surfaces.iter().flatten() {
            let look = self.level.looks.get(surface.look);
            if let Some(sum) = look.and_then(|l| light.get_mut(l.texture))
                && let Some(value) = surface.light
            {
                *sum = (sum.0 + value, sum.1 + 1.0);
            }
        }
        let textures = self.level.textures.iter().zip(&light);
        textures
            .map(|(t, (sum, count))| {
                let bright = *count > 0.0 && sum / count > 230.0 && !self.level.is_quake;
                (t.name.contains('~') || bright) && tool_material(&t.name).is_none()
            })
            .collect()
    }

    /// Lamps were textures that shine; here each needs a light in front of it.
    fn lamps(&self) -> Vec<Entity> {
        let shining = self.shining();
        let mut out: Vec<(DVec3, f64)> = Vec::new();
        for surface in self.level.surfaces.iter().flatten() {
            let look = self.level.looks.get(surface.look);
            if !look.is_some_and(|l| shining.get(l.texture) == Some(&true)) {
                continue;
            }
            let count = surface.outline.len() as f64;
            let middle = surface.outline.iter().sum::<DVec3>() / count + surface.normal * 12.0;
            let size = area(&surface.outline);
            let near = out.iter().position(|(at, _)| at.distance(middle) < 160.0);
            if let Some(i) = near {
                out[i].1 += size;
            } else {
                out.push((middle, size));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(MOST_LAMPS);
        let lamp = |(i, (at, size)): (usize, (DVec3, f64))| {
            let strength = (size / 4096.0 * 300.0).clamp(90.0, 700.0).round();
            Entity::point(format!("old_lamp_{i}"), "light")
                .with_property("origin", omni_map::format_origin(at))
                .with_property("_light", format!("255 240 215 {strength}"))
                .with_property("_lightHDR", "-1 -1 -1 1")
        };
        out.into_iter().enumerate().map(lamp).collect()
    }
}

/// `growth` tells how many pixels the picture has now for each it had.
fn axes(look: &TextureLook, growth: [f64; 2]) -> [UvAxis; 2] {
    [0, 1].map(|i| {
        let (axis, offset) = look.axes[i];
        let length = axis.length().max(1e-6);
        UvAxis {
            axis: axis / length,
            offset: offset * growth[i],
            scale: 1.0 / (length * growth[i]),
        }
    })
}
