//! Empires FGD catalog with `@include` resolution, `base(...)` inheritance,
//! and curated `<= 5`-control Essential Card fields (Paket 2.6 & 4.2a).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::fgd_builtin::BUILTIN_FGD;
use crate::fgd_builtin_emp55::BUILTIN_FGD_EMP55;
use crate::fgd_builtin_extra::BUILTIN_FGD_EXTRA;
use crate::fgd_builtin_secret_weapons::BUILTIN_FGD_SECRET_WEAPONS;
use crate::fgd_parser::{
    FgdClassKind, FgdHelper, FgdIoPort, FgdProperty, FgdSpawnflag, RawFgdClass, parse_fgd_source,
    push_unique_helper,
};
use crate::vpk::AssetError;

const ESSENTIAL_FIELDS_TOML: &str = include_str!("../../../games/empires/essential_fields.toml");
pub const MAX_ESSENTIAL_FIELDS: usize = 5;

/// Keyvalues that most classes inherit from common base classes such as `Targetname` or
/// `RenderFields`.
const SHARED_BASE_FIELDS: &[&str] = &[
    "targetname",
    "parentname",
    "origin",
    "angles",
    "renderfx",
    "rendermode",
    "renderamt",
    "rendercolor",
    "disablereceiveshadows",
    "disableshadows",
    "mindxlevel",
    "maxdxlevel",
    "mincpulevel",
    "maxcpulevel",
    "mingpulevel",
    "maxgpulevel",
    "disablex360",
    "shadowcastdist",
    "globalname",
    "effects",
    "ltime",
];

/// Tells whether a keyvalue belongs to the common base classes, not to one class in particular.
pub fn is_shared_base_field(name: &str) -> bool {
    SHARED_BASE_FIELDS
        .iter()
        .any(|shared| shared.eq_ignore_ascii_case(name))
}

/// Resolved entity class metadata with inherited properties, spawnflags, and I/O ports flattened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FgdClass {
    pub classname: String,
    pub is_solid: bool,
    pub description: String,
    pub studio_model: Option<String>,
    pub color: Option<[u8; 3]>,
    pub size: Option<([f64; 3], [f64; 3])>,
    pub helpers: Vec<FgdHelper>,
    pub properties: Vec<FgdProperty>,
    pub spawnflags: Vec<FgdSpawnflag>,
    pub inputs: Vec<FgdIoPort>,
    pub outputs: Vec<FgdIoPort>,
}

impl FgdClass {
    /// Look up one property by case-insensitive key name.
    pub fn property(&self, name: &str) -> Option<&FgdProperty> {
        self.properties
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Look up one input port by case-insensitive name.
    pub fn input(&self, name: &str) -> Option<&FgdIoPort> {
        self.inputs
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Look up one output port by case-insensitive name.
    pub fn output(&self, name: &str) -> Option<&FgdIoPort> {
        self.outputs
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }
}

#[derive(Debug, Clone, Deserialize)]
struct EssentialFieldsFile {
    classes: BTreeMap<String, Vec<String>>,
}

const VRAD_PLUSPLUS_FGD_EXT: &str = r#"
@ExtendClass = light
[
    _light_radius(float) : "Soft Shadow Radius (VRAD++)" : "0"
]
@ExtendClass = light_spot
[
    _light_radius(float) : "Soft Shadow Radius (VRAD++)" : "0"
]
@PointClass base(Targetname) lightcone() sphere(_fifty_percent_distance) sphere(_zero_percent_distance) = light_projected : "Baked texture-projecting spotlight (VRAD++, 0 FPS cost)"
[
    angles(angle) : "Angles" : "0 0 0"
    target(target_destination) : "Entity to point at" : ""
    texturename(string) : "Projected Texture (VTF)" : "effects/flashlight001"
    _light(color255) : "Brightness" : "255 255 255 200"
    _inner_cone(integer) : "Inner (bright) angle" : 30
    _cone(integer) : "Outer (fading) angle" : 45
    _exponent(integer) : "Focus" : 1
    _distance(integer) : "Maximum distance" : 0
    _fifty_percent_distance(float) : "50 percent falloff distance" : "0"
    _zero_percent_distance(float) : "0 percent falloff distance" : "0"
    pitch(angle_negative_pitch) : "Pitch" : -90
    spawnflags(flags) = [ 1 : "Initially dark" : 0 ]
]
@PointClass base(Targetname) color(255 255 128) = light_directional : "Extra baked directional light without falloff (VRAD++, 0 FPS cost)"
[
    angles(angle) : "Angles" : "0 315 0"
    pitch(integer) : "Pitch" : -45
    _light(color255) : "Brightness" : "255 245 225 200"
    _lightHDR(color255) : "Brightness HDR" : "-1 -1 -1 1"
    _lightscaleHDR(float) : "Brightness Scale HDR" : "0.7"
    SunSpreadAngle(float) : "Spread Angle" : 5
]
"#;

/// Flattened FGD catalog supporting real Empires FGDs and offline fallback.
#[derive(Debug, Clone)]
pub struct FgdCatalog {
    classes: BTreeMap<String, FgdClass>,
    essential_map: BTreeMap<String, Vec<String>>,
}

impl FgdCatalog {
    /// Load `empires.fgd` (plus `@include`d `base.fgd` / `halflife2.fgd`) from an Empires install.
    pub fn load_empires(game_dir: &Path) -> Result<Self, AssetError> {
        let empires_root = game_dir.parent().unwrap_or(game_dir);
        let candidates = [
            empires_root.join("bin").join("empires.fgd"),
            game_dir.join("bin").join("empires.fgd"),
            game_dir.join("empires.fgd"),
        ];
        let fgd_path = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                AssetError::NotFound(format!(
                    "empires.fgd not found under `{}`",
                    empires_root.display()
                ))
            })?;
        let mut visited = BTreeSet::new();
        let mut raw_classes = Vec::new();
        load_fgd_recursive(&fgd_path, &mut visited, &mut raw_classes)?;
        raw_classes.extend(parse_fgd_source(VRAD_PLUSPLUS_FGD_EXT).classes);
        Ok(Self::from_raw_classes(raw_classes))
    }

    /// Load one `.fgd` file and recursively follow relative `@include` directives.
    pub fn load_from_file(fgd_path: &Path) -> Result<Self, AssetError> {
        let mut visited = BTreeSet::new();
        let mut raw_classes = Vec::new();
        load_fgd_recursive(fgd_path, &mut visited, &mut raw_classes)?;
        Ok(Self::from_raw_classes(raw_classes))
    }

    /// Parse a single in-memory FGD string (no filesystem includes).
    pub fn from_fgd_str(src: &str) -> Self {
        let parsed = parse_fgd_source(src);
        Self::from_raw_classes(parsed.classes)
    }

    /// Built-in offline fallback catalog for core Source & Empires classes (for Wine / no-game runs).
    pub fn builtin_fallback() -> Self {
        let mut raw = parse_fgd_source(BUILTIN_FGD).classes;
        raw.extend(parse_fgd_source(BUILTIN_FGD_EXTRA).classes);
        raw.extend(parse_fgd_source(BUILTIN_FGD_EMP55).classes);
        raw.extend(parse_fgd_source(BUILTIN_FGD_SECRET_WEAPONS).classes);
        Self::from_raw_classes(raw)
    }

    pub fn len(&self) -> usize {
        self.classes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// Case-insensitive lookup of one placeable (`@PointClass` or `@SolidClass`) entity class.
    pub fn get(&self, classname: &str) -> Option<&FgdClass> {
        self.classes.get(&classname.to_ascii_lowercase())
    }

    /// Iterate over all resolved entity classes (`@PointClass` and `@SolidClass`).
    pub fn all_classes(&self) -> impl Iterator<Item = &FgdClass> {
        self.classes.values()
    }

    /// Search placeable classnames by case-insensitive substring.
    pub fn search(&self, query: &str, limit: usize) -> Vec<&FgdClass> {
        let q = query.trim().to_ascii_lowercase();
        let cap = limit.max(1);
        self.classes
            .values()
            .filter(|c| q.is_empty() || c.classname.to_ascii_lowercase().contains(&q))
            .take(cap)
            .collect()
    }

    /// Return at most `5` Essential Card properties for `classname` (BAUPLAN.md §11 cap `<= 5`).
    pub fn essential_fields(&self, classname: &str) -> Vec<FgdProperty> {
        let key = classname.to_ascii_lowercase();
        let Some(cls) = self.classes.get(&key) else {
            return Vec::new();
        };

        if let Some(curated) = self.essential_map.get(&key) {
            let mut picked = Vec::new();
            for field_name in curated {
                if picked.len() >= MAX_ESSENTIAL_FIELDS {
                    break;
                }
                if let Some(prop) = cls.property(field_name) {
                    picked.push(prop.clone());
                }
            }
            if !picked.is_empty() {
                return picked;
            }
        }

        // Shared base fields come first in inheritance order but say little about the class.
        let (shared, own): (Vec<&FgdProperty>, Vec<&FgdProperty>) = cls
            .properties
            .iter()
            .partition(|p| is_shared_base_field(&p.name));
        own.into_iter()
            .chain(shared)
            .take(MAX_ESSENTIAL_FIELDS)
            .cloned()
            .collect()
    }

    fn from_raw_classes(raw_classes: Vec<RawFgdClass>) -> Self {
        let mut base_classes: BTreeMap<String, RawFgdClass> = BTreeMap::new();
        let mut entity_classes: BTreeMap<String, RawFgdClass> = BTreeMap::new();
        let mut pending_extends: Vec<(String, RawFgdClass)> = Vec::new();

        for cls in raw_classes {
            let key = cls.name.to_ascii_lowercase();
            match cls.kind {
                FgdClassKind::Base => {
                    base_classes.insert(key, cls);
                }
                FgdClassKind::Point | FgdClassKind::Solid => {
                    entity_classes.insert(key, cls);
                }
                FgdClassKind::Extend => {
                    pending_extends.push((key, cls));
                }
            }
        }

        for (key, ext) in pending_extends {
            if let Some(existing) = entity_classes.get_mut(&key) {
                merge_raw(existing, ext);
            } else if let Some(existing) = base_classes.get_mut(&key) {
                merge_raw(existing, ext);
            }
        }

        let mut resolved = BTreeMap::new();
        for (key, raw) in &entity_classes {
            let mut acc = FlattenAcc::default();
            let mut visited_bases = BTreeSet::new();

            for base in &raw.bases {
                acc.flatten_base(
                    &base.to_ascii_lowercase(),
                    &base_classes,
                    &entity_classes,
                    &mut visited_bases,
                );
            }
            acc.apply(raw);
            for prop in &acc.props {
                if prop.value_type.eq_ignore_ascii_case("origin") {
                    push_unique_helper(
                        &mut acc.helpers,
                        FgdHelper::Origin {
                            property: prop.name.clone(),
                        },
                    );
                } else if prop.value_type.eq_ignore_ascii_case("axis") {
                    push_unique_helper(
                        &mut acc.helpers,
                        FgdHelper::Axis {
                            property: prop.name.clone(),
                        },
                    );
                } else if prop.value_type.eq_ignore_ascii_case("sidelist") {
                    push_unique_helper(
                        &mut acc.helpers,
                        FgdHelper::SideList {
                            property: prop.name.clone(),
                        },
                    );
                }
            }

            resolved.insert(
                key.clone(),
                FgdClass {
                    classname: raw.name.clone(),
                    is_solid: raw.kind == FgdClassKind::Solid,
                    description: raw.description.clone(),
                    studio_model: acc.studio,
                    color: acc.color,
                    size: acc.size,
                    helpers: acc.helpers,
                    properties: acc.props,
                    spawnflags: acc.flags,
                    inputs: acc.inputs,
                    outputs: acc.outputs,
                },
            );
        }

        let essential_map = load_essential_fields_map();
        Self {
            classes: resolved,
            essential_map,
        }
    }
}

#[derive(Default)]
struct FlattenAcc {
    props_map: BTreeMap<String, usize>,
    props: Vec<FgdProperty>,
    flags_map: BTreeMap<u32, usize>,
    flags: Vec<FgdSpawnflag>,
    inputs_map: BTreeMap<String, usize>,
    inputs: Vec<FgdIoPort>,
    outputs_map: BTreeMap<String, usize>,
    outputs: Vec<FgdIoPort>,
    studio: Option<String>,
    color: Option<[u8; 3]>,
    size: Option<([f64; 3], [f64; 3])>,
    helpers: Vec<FgdHelper>,
}

impl FlattenAcc {
    fn flatten_base(
        &mut self,
        key: &str,
        base_classes: &BTreeMap<String, RawFgdClass>,
        entity_classes: &BTreeMap<String, RawFgdClass>,
        visited: &mut BTreeSet<String>,
    ) {
        if !visited.insert(key.to_owned()) {
            return;
        }
        let Some(cls) = base_classes.get(key).or_else(|| entity_classes.get(key)) else {
            return;
        };
        for base in &cls.bases {
            self.flatten_base(
                &base.to_ascii_lowercase(),
                base_classes,
                entity_classes,
                visited,
            );
        }
        self.apply(cls);
    }

    fn apply(&mut self, cls: &RawFgdClass) {
        if cls.studio_model.is_some() {
            self.studio = cls.studio_model.clone();
        }
        if cls.color.is_some() {
            self.color = cls.color;
        }
        if cls.size.is_some() {
            self.size = cls.size;
        }
        for helper in &cls.helpers {
            push_unique_helper(&mut self.helpers, helper.clone());
        }
        for prop in &cls.properties {
            let pk = prop.name.to_ascii_lowercase();
            if let Some(&idx) = self.props_map.get(&pk) {
                self.props[idx] = prop.clone();
            } else {
                self.props_map.insert(pk, self.props.len());
                self.props.push(prop.clone());
            }
        }
        for sf in &cls.spawnflags {
            if let Some(&idx) = self.flags_map.get(&sf.bit) {
                self.flags[idx] = sf.clone();
            } else {
                self.flags_map.insert(sf.bit, self.flags.len());
                self.flags.push(sf.clone());
            }
        }
        merge_ports(&mut self.inputs_map, &mut self.inputs, &cls.inputs);
        merge_ports(&mut self.outputs_map, &mut self.outputs, &cls.outputs);
    }
}

fn merge_ports(
    index: &mut BTreeMap<String, usize>,
    dst: &mut Vec<FgdIoPort>,
    incoming: &[FgdIoPort],
) {
    for port in incoming {
        let key = port.name.to_ascii_lowercase();
        if let Some(&idx) = index.get(&key) {
            dst[idx] = port.clone();
        } else {
            index.insert(key, dst.len());
            dst.push(port.clone());
        }
    }
}

fn load_essential_fields_map() -> BTreeMap<String, Vec<String>> {
    toml::from_str::<EssentialFieldsFile>(ESSENTIAL_FIELDS_TOML)
        .map(|f| {
            f.classes
                .into_iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect()
        })
        .unwrap_or_default()
}

fn load_fgd_recursive(
    path: &Path,
    visited: &mut BTreeSet<PathBuf>,
    out: &mut Vec<RawFgdClass>,
) -> Result<(), AssetError> {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return Ok(());
    }
    let bytes = fs::read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    let parsed = parse_fgd_source(&text);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));

    for inc in parsed.includes {
        let inc_path = parent.join(inc.replace('\\', "/"));
        if inc_path.is_file() {
            load_fgd_recursive(&inc_path, visited, out)?;
        }
    }
    out.extend(parsed.classes);
    Ok(())
}

fn merge_raw(target: &mut RawFgdClass, ext: RawFgdClass) {
    for b in ext.bases {
        if !target.bases.iter().any(|x| x.eq_ignore_ascii_case(&b)) {
            target.bases.push(b);
        }
    }
    if target.description.is_empty() && !ext.description.is_empty() {
        target.description = ext.description;
    }
    if ext.studio_model.is_some() {
        target.studio_model = ext.studio_model;
    }
    if ext.color.is_some() {
        target.color = ext.color;
    }
    if ext.size.is_some() {
        target.size = ext.size;
    }
    for helper in ext.helpers {
        push_unique_helper(&mut target.helpers, helper);
    }
    target.properties.extend(ext.properties);
    target.spawnflags.extend(ext.spawnflags);
    target.inputs.extend(ext.inputs);
    target.outputs.extend(ext.outputs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_base_inheritance_choices_spawnflags_and_essential_cap() {
        let sample = r#"
@AutoVisGroup = "Doors" [ "Basic" [ "func_door" ] ]
@BaseClass = Door [
    speed(float) : "Speed" : "100" : "Door movement speed."
    wait(integer) : "Delay" : 4 : "Wait before close."
    lip(integer) : "Lip" : 0
    spawnflags(flags) = [
        1 : "Starts Open" : 0
        256 : "Use Opens" : 1
    ]
]
@SolidClass base(Door) = func_door : "A brush " + "door." [
    movedir(angle) : "Move Direction" : "0 90 0"
    filtername(filterclass) : "Block Filter" : : "Optional filter"
    input Open(void) : "Open the door"
    output OnOpen(void) : "Fired on open"
]
"#;
        let cat = FgdCatalog::from_fgd_str(sample);
        let door = cat.get("func_door").expect("func_door");
        assert!(door.is_solid);
        assert_eq!(door.description, "A brush door.");
        assert!(door.property("speed").is_some());
        assert!(door.property("movedir").is_some());
        assert!(door.property("wait").is_some());
        assert!(door.property("lip").is_some());
        assert_eq!(door.spawnflags.len(), 2);
        assert!(door.input("open").is_some());
        assert!(door.output("onopen").is_some());

        let essential = cat.essential_fields("func_door");
        assert!(!essential.is_empty() && essential.len() <= MAX_ESSENTIAL_FIELDS);
        assert_eq!(essential[0].name, "movedir");
    }

    #[test]
    fn builtin_fallback_covers_core_classes_within_essential_cap() {
        let cat = FgdCatalog::builtin_fallback();
        for cls in [
            "worldspawn",
            "func_door",
            "light",
            "light_dynamic",
            "light_spot",
            "env_sprite",
            "light_environment",
            "env_fog_controller",
            "emp_info_params",
            "emp_imp_commander",
            "emp_info_player_imp",
        ] {
            assert!(cat.get(cls).is_some(), "missing fallback `{cls}`");
            let ess = cat.essential_fields(cls);
            assert!(!ess.is_empty() && ess.len() <= MAX_ESSENTIAL_FIELDS);
        }
    }
}
