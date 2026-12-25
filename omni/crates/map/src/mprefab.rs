//! Pure-domain Schema v1 `.mprefab` contract, path-budget rules, scale presets, and native
//! placement builder (`prop_static` + inscribed 16-HU VIS blockers + zone brush entities).
//!
//! Zero filesystem access, zero `unsafe`, zero raw stdlib float trig (`glam` `libm` only).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::map_zones::MapZoneKind;
use crate::sha256::Sha256;

pub(crate) use crate::mprefab_place::mprefab_editor_meta;
pub use crate::mprefab_place::{
    MprefabPlacementConfig, MprefabPlacementOutput, build_mprefab_placement,
};

pub const MPREFAB_SCHEMA_VERSION: u32 = 1;
pub const MPREFAB_MODEL_NAMESPACE: &str = "mapire_custom";
pub const MPREFAB_MODEL_ROOT_POSIX: &str = "models/mapire_custom";
pub const MAX_STUDIOHDR_MODELNAME_LEN: usize = 63;
/// `models/mapire_custom` (20) + `/` (1) + id (N) + `/` (1) + id (N) + `.mdl` (4) <= 63 => N <= 18.
pub const MAX_GLB_ASSET_ID_LEN: usize =
    (MAX_STUDIOHDR_MODELNAME_LEN - MPREFAB_MODEL_ROOT_POSIX.len() - 6) / 2;

pub const MPREFAB_ID_KEY: &str = "_omni_mprefab_id";
pub const MPREFAB_INST_KEY: &str = "_omni_mprefab_inst";
pub const MPREFAB_SHA256_KEY: &str = "_omni_mprefab_sha256";
pub const MPREFAB_PATH_KEY: &str = "_omni_mprefab_path";
pub const MPREFAB_ROLE_KEY: &str = "_omni_mprefab_role";

pub const MPREFAB_ROLE_PROP: &str = "prop";
pub const MPREFAB_ROLE_VIS_BLOCKER: &str = "vis_blocker";
pub const MPREFAB_ROLE_VIS_SEALER: &str = "vis_sealer";
pub const MPREFAB_ROLE_PLAYERCLIP_CORE: &str = "playerclip_core";
pub const MPREFAB_ROLE_ZONE: &str = "zone";

const DEFAULT_HU_PER_METER_METRIC: f64 = 39.370_078_7;
const SOURCE_52_HU_PER_METER: f64 = 52.493_438_3;

/// glTF meter -> Hammer Units conversion preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlbScalePreset {
    #[serde(rename = "source_52")]
    Source52,
    Grid48,
    Grid40,
    Metric,
    Grid64,
    Hu,
    Custom(f64),
}

impl GlbScalePreset {
    /// Returns the scale factor in Hammer Units per meter / glTF unit.
    pub fn hu_per_meter(&self) -> f64 {
        match *self {
            Self::Source52 => SOURCE_52_HU_PER_METER,
            Self::Grid48 => 48.0,
            Self::Grid40 => 40.0,
            Self::Metric => DEFAULT_HU_PER_METER_METRIC,
            Self::Grid64 => 64.0,
            Self::Hu => 1.0,
            Self::Custom(v) if v.is_finite() && v > 0.0 => v,
            Self::Custom(_) => SOURCE_52_HU_PER_METER,
        }
    }

    /// Returns the canonical preset key string.
    pub fn preset_key(&self) -> &'static str {
        match *self {
            Self::Source52 => "source_52",
            Self::Grid48 => "grid48",
            Self::Grid40 => "grid40",
            Self::Metric => "metric",
            Self::Grid64 => "grid64",
            Self::Hu => "hu",
            Self::Custom(_) => "custom",
        }
    }
}

/// Validates an `.mprefab` `asset_id` (`^[a-z0-9_]+$`).
pub fn validate_mprefab_asset_id(asset_id: &str) -> Result<String, String> {
    let cleaned = asset_id.trim();
    if cleaned.is_empty()
        || !cleaned
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        return Err(format!(
            "Invalid mprefab asset_id '{asset_id}': must match ^[a-z0-9_]+$"
        ));
    }
    Ok(cleaned.to_owned())
}

/// Derives a collision-resistant lowercase ASCII `asset_id` fitting inside `studiohdr_t.name[64]`.
pub fn derive_glb_asset_id(raw_name_or_path: &str) -> Result<String, String> {
    let text = raw_name_or_path.trim();
    let base = text.rsplit(['/', '\\']).next().unwrap_or(text);
    let low_base = base.to_ascii_lowercase();
    let stem = [".glb", ".gltf", ".mprefab", ".blend"]
        .iter()
        .find_map(|ext| low_base.strip_suffix(ext))
        .unwrap_or(&low_base);

    let mut cleaned = String::with_capacity(stem.len());
    let mut prev_underscore = false;
    for ch in stem.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            cleaned.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !cleaned.is_empty() {
            cleaned.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = cleaned.trim_matches('_');
    let mut normalized = if trimmed.is_empty() {
        "glb_asset".to_owned()
    } else {
        trimmed.to_owned()
    };
    if normalized.as_bytes()[0].is_ascii_digit() {
        normalized.insert_str(0, "g_");
    }
    if normalized.len() <= MAX_GLB_ASSET_ID_LEN {
        return validate_mprefab_asset_id(&normalized);
    }
    let mut hasher = Sha256::new();
    hasher.update(normalized.as_bytes());
    let digest = &hasher.finalize_hex()[..6];
    let prefix_cap = MAX_GLB_ASSET_ID_LEN - 1 - digest.len();
    let prefix = normalized[..prefix_cap].trim_end_matches('_');
    let head = if prefix.is_empty() { "glb" } else { prefix };
    validate_mprefab_asset_id(&format!("{head}_{digest}"))
}

/// Validates that `models/mapire_custom/<asset_id>/<asset_id>.mdl` fits in `<= 63` ASCII bytes.
pub fn validate_glb_model_path_budget(asset_id: &str) -> Result<String, String> {
    let clean_id = validate_mprefab_asset_id(asset_id)?;
    let full = format!("{MPREFAB_MODEL_ROOT_POSIX}/{clean_id}/{clean_id}.mdl");
    if full.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Model path '{full}' is {} bytes, exceeding studiohdr_t.name[64] limit ({MAX_STUDIOHDR_MODELNAME_LEN} bytes; max asset_id len {MAX_GLB_ASSET_ID_LEN})",
            full.len()
        ));
    }
    Ok(full)
}

/// Validates and normalizes a Source relative asset path (strictly lowercase POSIX `/`).
pub fn normalize_mprefab_posix_path(raw_path: &str) -> Result<String, String> {
    let cleaned = raw_path.trim();
    if cleaned.is_empty() {
        return Err("Source asset path must not be empty".to_owned());
    }
    if cleaned.contains('\\') {
        return Err(format!(
            "Source asset path must use POSIX '/' slashes, got '{raw_path}'"
        ));
    }
    if cleaned.starts_with('/') || cleaned.split('/').any(|seg| seg == "..") {
        return Err(format!(
            "Source asset path must be relative without '..': '{raw_path}'"
        ));
    }
    if cleaned.bytes().any(|b| b.is_ascii_uppercase()) {
        return Err(format!(
            "Source asset path must be lowercase, got '{raw_path}'"
        ));
    }
    let mut out = String::with_capacity(cleaned.len());
    let mut prev_slash = false;
    for ch in cleaned.chars() {
        if ch == '/' {
            if !prev_slash {
                out.push('/');
            }
            prev_slash = true;
        } else {
            out.push(ch);
            prev_slash = false;
        }
    }
    Ok(out)
}

/// Maps an `.mprefab` manifest `zone_type` string onto Empires' [`MapZoneKind`].
pub fn map_mprefab_zone_type(zone_type: &str) -> Option<MapZoneKind> {
    let key = zone_type
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_");
    match key.as_str() {
        "comm_restrict" | "emp_comm_restrict" | "no_build" => Some(MapZoneKind::CommRestrict),
        "player_clip" | "playerclip" => Some(MapZoneKind::PlayerClip),
        "block_bullets" | "blockbullets" => Some(MapZoneKind::BlockBullets),
        "clip" | "clip_all" | "npc_clip" | "vehicle_clip" => Some(MapZoneKind::ClipAll),
        "eng_restrict" | "emp_eng_restrict" => Some(MapZoneKind::EngRestrict),
        "mine_restrict" | "emp_mine_restrict" => Some(MapZoneKind::MineRestrict),
        "infantry_restrict" | "emp_infantry_restrict" => Some(MapZoneKind::InfantryRestrict),
        "trigger_hurt" => Some(MapZoneKind::TriggerHurt),
        "vehicle_repair" => Some(MapZoneKind::VehicleRepair),
        "vehicle_spawn" => Some(MapZoneKind::VehicleSpawn),
        "nav_avoid" | "func_nav_avoid" => Some(MapZoneKind::NavAvoid),
        "nav_prefer" | "func_nav_prefer" => Some(MapZoneKind::NavPrefer),
        "nav_blocker" | "func_nav_blocker" => Some(MapZoneKind::NavBlocker),
        _ => None,
    }
}

fn default_scale_mode() -> String {
    "metric".to_owned()
}
fn default_hu_per_unit() -> f64 {
    DEFAULT_HU_PER_METER_METRIC
}
fn default_kind() -> String {
    "prefab".to_owned()
}
fn default_surfaceprop() -> String {
    "concrete".to_owned()
}
fn default_collision_mode() -> String {
    "convex".to_owned()
}
fn default_solid_count() -> u32 {
    1
}

/// Nested `bounds_hu.{min,max,size}` block matching real `.mprefab` `manifest.json` files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprefabBoundsHu {
    pub min: [f64; 3],
    pub max: [f64; 3],
    #[serde(default)]
    pub size: [f64; 3],
}

impl MprefabBoundsHu {
    pub fn normalized(&self) -> ([f64; 3], [f64; 3]) {
        let (a, b) = (self.min, self.max);
        (
            [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
            [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
        )
    }
}

/// Nested `scale.{mode,hu_per_blender_unit}` metadata in Schema v1 manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprefabScaleMeta {
    #[serde(default = "default_scale_mode")]
    pub mode: String,
    #[serde(default = "default_hu_per_unit")]
    pub hu_per_blender_unit: f64,
}

impl Default for MprefabScaleMeta {
    fn default() -> Self {
        Self {
            mode: default_scale_mode(),
            hu_per_blender_unit: default_hu_per_unit(),
        }
    }
}

/// Nested `collision.{mode,solid_count,auto_generated,phy_concave_flag,surfaceprop}` metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprefabCollisionMeta {
    #[serde(default = "default_collision_mode")]
    pub mode: String,
    #[serde(default = "default_solid_count")]
    pub solid_count: u32,
    #[serde(default)]
    pub auto_generated: bool,
    #[serde(default)]
    pub phy_concave_flag: bool,
    #[serde(default = "default_surfaceprop")]
    pub surfaceprop: String,
}

impl Default for MprefabCollisionMeta {
    fn default() -> Self {
        Self {
            mode: default_collision_mode(),
            solid_count: default_solid_count(),
            auto_generated: false,
            phy_concave_flag: false,
            surfaceprop: default_surfaceprop(),
        }
    }
}

/// Optional `geometry` metadata in Schema v1 manifests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MprefabGeometryMeta {
    #[serde(default)]
    pub triangle_count: u32,
    #[serde(default)]
    pub lod0_vertices: u32,
    #[serde(default)]
    pub material_count: u32,
    #[serde(default)]
    pub mdl_version: u32,
    #[serde(default)]
    pub mdl_checksum: i64,
}

#[derive(Deserialize)]
struct VolumeDe {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    material: Option<String>,
    #[serde(default)]
    zone_type: Option<String>,
    #[serde(default)]
    min_hu: Option<[f64; 3]>,
    #[serde(default)]
    max_hu: Option<[f64; 3]>,
    #[serde(default)]
    aabb: Option<MprefabBoundsHu>,
    #[serde(default)]
    vertices_hu: Vec<[f64; 3]>,
}

fn resolve_volume_bounds(raw: &VolumeDe, label: &str) -> Result<([f64; 3], [f64; 3]), String> {
    match (&raw.aabb, raw.min_hu, raw.max_hu) {
        (Some(bb), _, _) => Ok(bb.normalized()),
        (None, Some(lo), Some(hi)) => Ok(MprefabBoundsHu {
            min: lo,
            max: hi,
            size: [0.0; 3],
        }
        .normalized()),
        _ => Err(format!(
            "{label} requires `min_hu`/`max_hu` or `aabb.{{min,max}}`"
        )),
    }
}

/// Local-space VIS blocker box in Schema v1 manifests.
#[derive(Debug, Clone, PartialEq)]
pub struct MprefabVisBlocker {
    pub name: String,
    pub material: String,
    pub min_hu: [f64; 3],
    pub max_hu: [f64; 3],
}

impl Serialize for MprefabVisBlocker {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct VisSer<'a> {
            name: &'a str,
            material: &'a str,
            min_hu: [f64; 3],
            max_hu: [f64; 3],
        }
        VisSer {
            name: &self.name,
            material: &self.material,
            min_hu: self.min_hu,
            max_hu: self.max_hu,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for MprefabVisBlocker {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = VolumeDe::deserialize(deserializer)?;
        let (min_hu, max_hu) =
            resolve_volume_bounds(&raw, "vis_blocker").map_err(serde::de::Error::custom)?;
        let mat = raw
            .material
            .unwrap_or_else(|| "tools/toolsnodraw".to_owned());
        Ok(Self {
            name: raw.name.unwrap_or_else(|| "vis_blocker".to_owned()),
            material: mat.trim().replace('\\', "/").to_ascii_lowercase(),
            min_hu,
            max_hu,
        })
    }
}

/// Local-space gameplay, clip, or nav zone volume in Schema v1 manifests.
#[derive(Debug, Clone, PartialEq)]
pub struct MprefabZone {
    pub name: String,
    pub zone_type: String,
    pub min_hu: [f64; 3],
    pub max_hu: [f64; 3],
    pub vertices_hu: Vec<[f64; 3]>,
}

impl Serialize for MprefabZone {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct ZoneSer<'a> {
            name: &'a str,
            zone_type: &'a str,
            min_hu: [f64; 3],
            max_hu: [f64; 3],
            #[serde(skip_serializing_if = "Option::is_none")]
            vertices_hu: Option<&'a [[f64; 3]]>,
        }
        let verts = (!self.vertices_hu.is_empty()).then_some(self.vertices_hu.as_slice());
        ZoneSer {
            name: &self.name,
            zone_type: &self.zone_type,
            min_hu: self.min_hu,
            max_hu: self.max_hu,
            vertices_hu: verts,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for MprefabZone {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = VolumeDe::deserialize(deserializer)?;
        let (min_hu, max_hu) =
            resolve_volume_bounds(&raw, "zone").map_err(serde::de::Error::custom)?;
        let zt = raw.zone_type.unwrap_or_else(|| "comm_restrict".to_owned());
        Ok(Self {
            name: raw.name.unwrap_or_else(|| "zone".to_owned()),
            zone_type: zt.trim().to_ascii_lowercase(),
            min_hu,
            max_hu,
            vertices_hu: raw.vertices_hu,
        })
    }
}

/// Schema v1 `.mprefab` `manifest.json` data contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprefabManifest {
    pub schema_version: u32,
    pub asset_id: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub scale: MprefabScaleMeta,
    pub bounds_hu: MprefabBoundsHu,
    #[serde(default)]
    pub ground_origin_hu: [f64; 3],
    pub model_path: String,
    #[serde(default = "default_surfaceprop")]
    pub surfaceprop: String,
    #[serde(default)]
    pub geometry: MprefabGeometryMeta,
    #[serde(default)]
    pub collision: MprefabCollisionMeta,
    #[serde(default)]
    pub materials: Vec<String>,
    #[serde(default)]
    pub pak_files: Vec<String>,
    #[serde(default)]
    pub vis_blockers: Vec<MprefabVisBlocker>,
    #[serde(default)]
    pub zones: Vec<MprefabZone>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
}

impl MprefabManifest {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MPREFAB_SCHEMA_VERSION {
            return Err(format!(
                "Unsupported .mprefab schema_version {} (expected {MPREFAB_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        validate_mprefab_asset_id(&self.asset_id)?;
        normalize_mprefab_posix_path(&self.model_path)?;
        Ok(())
    }

    pub fn is_solid(&self) -> bool {
        self.collision.solid_count > 0 && !self.collision.mode.eq_ignore_ascii_case("nonsolid")
    }

    pub fn scaled_bounds_hu(&self, scale: f64) -> ([f64; 3], [f64; 3]) {
        let (mn, mx) = self.bounds_hu.normalized();
        (
            [mn[0] * scale, mn[1] * scale, mn[2] * scale],
            [mx[0] * scale, mx[1] * scale, mx[2] * scale],
        )
    }

    pub fn footprint_radius_hu(&self, scale: f64) -> f64 {
        let (mn, mx) = self.scaled_bounds_hu(scale);
        let hx = mn[0].abs().max(mx[0].abs());
        let hy = mn[1].abs().max(mx[1].abs());
        (hx * hx + hy * hy).sqrt().max(16.0)
    }
}
