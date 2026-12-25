use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::disp_grid::DisplacementGrid;
use crate::disp_vmf::parse_dispinfo_vmf;
use crate::error::GeometryError;
use crate::geometry::{Aabb, BlockMetrics, Plane, ReconstructedBlock, UvAxis};
use crate::reconstruct::{collect_canonical_vertices, reconstruct_block};
use crate::validate::validate_block;
use crate::vmf_meta::{EditorMeta, VmfPreservedBlocks};

const MIN_AABB_EXTENT: f64 = 1e-6;

/// Source Engine Entity I/O connection (`Output -> Target:Input(Parameter)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoConnection {
    pub output: String,
    pub target: String,
    pub input: String,
    #[serde(default)]
    pub parameter: String,
    #[serde(default)]
    pub delay: f64,
    #[serde(default = "default_refire_count")]
    pub refire_count: i32,
}

fn default_refire_count() -> i32 {
    -1
}

impl IoConnection {
    /// Parses a VMF `connections` value (`target,input,param,delay,refire` or `\x1b`-delimited).
    pub fn parse_vmf_value(output: impl Into<String>, value: &str) -> Option<Self> {
        let sep = if value.contains('\x1b') { '\x1b' } else { ',' };
        let parts: Vec<&str> = value.split(sep).collect();
        if parts.len() < 2 {
            return None;
        }
        let target = parts[0].to_string();
        let input = parts[1].to_string();
        let (parameter, delay_str, refire_str) = if parts.len() > 5 && sep == ',' {
            (
                parts[2..parts.len() - 2].join(","),
                parts[parts.len() - 2],
                parts[parts.len() - 1],
            )
        } else {
            (
                parts.get(2).copied().unwrap_or("").to_string(),
                parts.get(3).copied().unwrap_or("0"),
                parts.get(4).copied().unwrap_or("-1"),
            )
        };
        let delay = delay_str
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let refire_count = refire_str.trim().parse::<i32>().unwrap_or(-1);
        Some(Self {
            output: output.into(),
            target,
            input,
            parameter,
            delay,
            refire_count,
        })
    }

    /// Formats the connection value for VMF export, using `\x1b` if any text field contains `,`.
    pub fn to_vmf_value(&self) -> String {
        let sep = if self.target.contains(',')
            || self.input.contains(',')
            || self.parameter.contains(',')
        {
            '\x1b'
        } else {
            ','
        };
        self.to_vmf_value_with_sep(sep)
    }

    /// Formats the connection value using an explicit separator (`','` or `'\x1b'`).
    pub fn to_vmf_value_with_sep(&self, sep: char) -> String {
        format!(
            "{}{sep}{}{sep}{}{sep}{}{sep}{}",
            self.target,
            self.input,
            self.parameter,
            format_coord(self.delay),
            self.refire_count
        )
    }
}

/// Hammer / VMF visgroup definition stored on `Map`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisgroupDef {
    pub id: u32,
    pub name: String,
    pub color: [u8; 3],
}

/// Single textured planar face of a convex `Block`.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    pub plane: Plane,
    pub material: String,
    pub u_axis: UvAxis,
    pub v_axis: UvAxis,
    pub rotation: f64,
    pub lightmap_scale: u32,
    pub smoothing_groups: u32,
    /// Optional Copy-on-Write typed displacement grid (`Power 2/3/4`).
    pub displacement: Option<Arc<DisplacementGrid>>,
    /// Preserved Source VMF numeric `side.id` so `info_overlay` `sides` references stay stable.
    pub vmf_side_id: Option<u64>,
}

#[derive(Serialize)]
struct FaceSer<'a> {
    plane: &'a Plane,
    material: &'a str,
    u_axis: &'a UvAxis,
    v_axis: &'a UvAxis,
    rotation: f64,
    lightmap_scale: u32,
    smoothing_groups: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    displacement: Option<&'a DisplacementGrid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vmf_side_id: Option<u64>,
}

#[derive(Deserialize)]
struct FaceDe {
    plane: Plane,
    material: String,
    u_axis: UvAxis,
    v_axis: UvAxis,
    rotation: f64,
    lightmap_scale: u32,
    smoothing_groups: u32,
    #[serde(default)]
    displacement: Option<DisplacementGrid>,
    #[serde(default)]
    dispinfo_raw: Option<String>,
    #[serde(default)]
    vmf_side_id: Option<u64>,
}

impl Serialize for Face {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        FaceSer {
            plane: &self.plane,
            material: &self.material,
            u_axis: &self.u_axis,
            v_axis: &self.v_axis,
            rotation: self.rotation,
            lightmap_scale: self.lightmap_scale,
            smoothing_groups: self.smoothing_groups,
            displacement: self.displacement.as_deref(),
            vmf_side_id: self.vmf_side_id,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Face {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = FaceDe::deserialize(deserializer)?;
        let displacement = match (raw.displacement, raw.dispinfo_raw) {
            (Some(grid), _) => Some(Arc::new(grid)),
            (None, Some(legacy)) => {
                let grid = parse_dispinfo_vmf(&legacy).map_err(serde::de::Error::custom)?;
                Some(Arc::new(grid))
            }
            (None, None) => None,
        };
        Ok(Self {
            plane: raw.plane,
            material: raw.material,
            u_axis: raw.u_axis,
            v_axis: raw.v_axis,
            rotation: raw.rotation,
            lightmap_scale: raw.lightmap_scale,
            smoothing_groups: raw.smoothing_groups,
            displacement,
            vmf_side_id: raw.vmf_side_id,
        })
    }
}

impl Face {
    /// Constructs a face with Hammer-standard world-aligned UVs and default surface parameters.
    pub fn new(plane: Plane, material: impl Into<String>) -> Self {
        let (u_axis, v_axis) = UvAxis::world_aligned(plane.normal);
        Self {
            plane,
            material: material.into(),
            u_axis,
            v_axis,
            rotation: 0.0,
            lightmap_scale: 16,
            smoothing_groups: 0,
            displacement: None,
            vmf_side_id: None,
        }
    }

    /// Translates the face plane (and any attached displacement grid `start_pos`) by `delta`.
    pub fn translate(&mut self, delta: DVec3) {
        self.plane.translate(delta);
        if delta.is_finite()
            && delta.length_squared() >= 1e-18
            && let Some(disp) = &mut self.displacement
        {
            Arc::make_mut(disp).translate(delta);
        }
    }
}

/// Convex brush solid defined by four or more bounding half-space faces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub id: String,
    pub name: Option<String>,
    pub faces: Vec<Face>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visgroup_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmf_solid_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_meta: Option<EditorMeta>,
}

impl Block {
    /// Creates an axis-aligned 6-face rectangular block spanning `[min, max]`.
    pub fn from_aabb(
        id: impl Into<String>,
        min: DVec3,
        max: DVec3,
        material: impl Into<String>,
    ) -> Result<Self, GeometryError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(GeometryError::DegenerateBounds);
        }
        let size = max - min;
        if size.x <= MIN_AABB_EXTENT || size.y <= MIN_AABB_EXTENT || size.z <= MIN_AABB_EXTENT {
            return Err(GeometryError::DegenerateBounds);
        }
        let mat = material.into();
        let planes = [
            Plane {
                normal: -DVec3::X,
                distance: -min.x,
            },
            Plane {
                normal: DVec3::X,
                distance: max.x,
            },
            Plane {
                normal: -DVec3::Y,
                distance: -min.y,
            },
            Plane {
                normal: DVec3::Y,
                distance: max.y,
            },
            Plane {
                normal: -DVec3::Z,
                distance: -min.z,
            },
            Plane {
                normal: DVec3::Z,
                distance: max.z,
            },
        ];
        let faces = planes
            .into_iter()
            .map(|plane| Face::new(plane, mat.clone()))
            .collect();
        Ok(Self {
            id: id.into(),
            name: None,
            faces,
            visgroup_ids: Vec::new(),
            vmf_solid_id: None,
            editor_meta: None,
        })
    }

    /// Clears preserved VMF numeric solid and side IDs so duplicated/pasted geometry never
    /// collides with original `info_overlay` face references.
    pub fn clear_vmf_ids(&mut self) {
        self.vmf_solid_id = None;
        for face in &mut self.faces {
            face.vmf_side_id = None;
        }
    }

    /// Reconstructs exact convex face polygons, UVs, bounds, and volume in `f64`.
    pub fn reconstruct(&self) -> Result<ReconstructedBlock, GeometryError> {
        reconstruct_block(self)
    }

    /// Validates closed-manifold convexity and returns block metrics.
    pub fn validate(&self) -> Result<BlockMetrics, GeometryError> {
        validate_block(self)
    }

    /// Returns canonically sorted, deduplicated corner vertices of this convex block.
    pub fn vertices(&self) -> Result<Vec<DVec3>, GeometryError> {
        let reconstructed = self.reconstruct()?;
        Ok(collect_canonical_vertices(&reconstructed.faces))
    }

    /// Returns the reconstructed axis-aligned bounding box of this block.
    pub fn bounds(&self) -> Result<Aabb, GeometryError> {
        Ok(self.reconstruct()?.bounds)
    }

    /// Translates all faces of this block by `delta` in Hammer Units.
    pub fn translate(&mut self, delta: DVec3) {
        for face in &mut self.faces {
            face.translate(delta);
        }
    }
}

/// Point entity (`blocks` empty) or brush entity (`blocks` non-empty, e.g. `func_door`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    pub classname: String,
    pub properties: BTreeMap<String, String>,
    pub blocks: Vec<Block>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connections: Vec<IoConnection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visgroup_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmf_entity_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_meta: Option<EditorMeta>,
}

impl Entity {
    /// Creates a point entity with no embedded brush blocks.
    pub fn point(id: impl Into<String>, classname: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: None,
            classname: classname.into(),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            connections: Vec::new(),
            visgroup_ids: Vec::new(),
            vmf_entity_id: None,
            editor_meta: None,
        }
    }

    /// Creates a brush entity owning one or more convex blocks.
    pub fn brush(id: impl Into<String>, classname: impl Into<String>, blocks: Vec<Block>) -> Self {
        Self {
            id: id.into(),
            name: None,
            classname: classname.into(),
            properties: BTreeMap::new(),
            blocks,
            connections: Vec::new(),
            visgroup_ids: Vec::new(),
            vmf_entity_id: None,
            editor_meta: None,
        }
    }

    /// Clears preserved VMF numeric entity, solid, and side IDs on cloned entities.
    pub fn clear_vmf_ids(&mut self) {
        self.vmf_entity_id = None;
        for block in &mut self.blocks {
            block.clear_vmf_ids();
        }
    }

    /// Sets the human-readable name and returns `self` for chaining.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Inserts or replaces a key-value property and returns `self` for chaining.
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// Returns `true` when this entity owns at least one brush block.
    pub fn is_brush_entity(&self) -> bool {
        !self.blocks.is_empty()
    }

    /// Parses the `"origin"` property (`"x y z"`, case-insensitive fallback) if present and valid.
    pub fn origin(&self) -> Option<DVec3> {
        let raw = self.properties.get("origin").or_else(|| {
            self.properties
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("origin"))
                .map(|(_, v)| v)
        })?;
        parse_space_vec3(raw)
    }

    /// Translates this entity (`"origin"`, `info_overlay` `"BasisOrigin"`, and all owned brush blocks).
    pub fn translate(&mut self, delta: DVec3) {
        if !delta.is_finite() {
            return;
        }
        if let Some(origin_key) = self
            .properties
            .keys()
            .find(|k| k.eq_ignore_ascii_case("origin"))
            .cloned()
            && let Some(origin) = self.origin()
        {
            self.properties
                .insert(origin_key, format_origin(origin + delta));
        }
        if let Some(basis_key) = self
            .properties
            .keys()
            .find(|k| k.eq_ignore_ascii_case("BasisOrigin"))
            .cloned()
            && let Some(basis) = self
                .properties
                .get(&basis_key)
                .and_then(|v| parse_space_vec3(v))
        {
            self.properties
                .insert(basis_key, format_origin(basis + delta));
        }
        for block in &mut self.blocks {
            block.translate(delta);
        }
    }
}

pub(crate) fn parse_space_vec3(raw: &str) -> Option<DVec3> {
    let mut parts = raw.split_whitespace();
    let x: f64 = parts.next()?.parse().ok()?;
    let y: f64 = parts.next()?.parse().ok()?;
    let z: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let v = DVec3::new(x, y, z);
    v.is_finite().then_some(v)
}

pub(crate) fn format_origin(v: DVec3) -> String {
    format!(
        "{} {} {}",
        format_coord(v.x),
        format_coord(v.y),
        format_coord(v.z)
    )
}

fn format_coord(value: f64) -> String {
    let cleaned = if value.abs() < 1e-9 { 0.0 } else { value };
    let formatted = format!("{cleaned:.6}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Complete map representation: worldspawn properties, world geometry blocks, and entities.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Map {
    pub world_properties: BTreeMap<String, String>,
    pub blocks: Vec<Block>,
    pub entities: Vec<Entity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visgroups: Vec<VisgroupDef>,
    #[serde(default, skip_serializing_if = "VmfPreservedBlocks::is_empty")]
    pub vmf_extra: VmfPreservedBlocks,
}

impl Map {
    /// Creates an empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a sealed rectangular room (`384 x 256 x 160` interior, `16` HU walls) containing a
    /// centered `light` entity.
    pub fn sealed_test_room() -> Result<Self, GeometryError> {
        Self::build_test_room(false)
    }

    /// Builds the same room with one wall removed so VBSP leak detection fails.
    pub fn leaking_test_room() -> Result<Self, GeometryError> {
        Self::build_test_room(true)
    }

    fn build_test_room(omit_east_wall: bool) -> Result<Self, GeometryError> {
        let mut map = Self::new();
        map.world_properties
            .insert("skyname".to_string(), "sky_day01_01".to_string());

        // Interior: x in [0, 384], y in [0, 256], z in [0, 160]; wall thickness: 16 HU.
        let t = 16.0;
        let (w, d, h) = (384.0, 256.0, 160.0);

        map.blocks.push(Block::from_aabb(
            "floor",
            DVec3::new(-t, -t, -t),
            DVec3::new(w + t, d + t, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )?);
        map.blocks.push(Block::from_aabb(
            "ceiling",
            DVec3::new(-t, -t, h),
            DVec3::new(w + t, d + t, h + t),
            "DEV/DEV_MEASUREGENERIC01B",
        )?);
        map.blocks.push(Block::from_aabb(
            "wall_west",
            DVec3::new(-t, 0.0, 0.0),
            DVec3::new(0.0, d, h),
            "DEV/DEV_MEASUREWALL01A",
        )?);
        if !omit_east_wall {
            map.blocks.push(Block::from_aabb(
                "wall_east",
                DVec3::new(w, 0.0, 0.0),
                DVec3::new(w + t, d, h),
                "DEV/DEV_MEASUREWALL01A",
            )?);
        }
        map.blocks.push(Block::from_aabb(
            "wall_south",
            DVec3::new(-t, -t, 0.0),
            DVec3::new(w + t, 0.0, h),
            "DEV/DEV_MEASUREWALL01A",
        )?);
        map.blocks.push(Block::from_aabb(
            "wall_north",
            DVec3::new(-t, d, 0.0),
            DVec3::new(w + t, d + t, h),
            "DEV/DEV_MEASUREWALL01A",
        )?);

        map.entities.push(
            Entity::point("light_center", "light")
                .with_property("origin", "192 128 128")
                .with_property("_light", "255 245 220 300"),
        );

        Ok(map)
    }
}
