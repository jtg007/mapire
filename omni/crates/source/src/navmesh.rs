//! Pure-Rust Source Engine `.nav` mesh reader (v16, sub0) (Paket 7.3).
//!
//! Direct port of `source/navmesh.py`: parses strictly to EOF (rejecting truncated records,
//! bad magic, unsupported version/subversion, trailing bytes, duplicate IDs, and dangling links).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::vpk::AssetError;

pub use crate::navmesh_verify::{
    MAX_SPAWN_TO_NAV_DIST_HU, NavPairReachability, NavPointLocation, NavVerificationReport,
    nav_components, nav_reachable_from, verify_nav_mesh_for_map,
};

pub const NAV_MAGIC: u32 = 0xFEED_FACE;
pub const SUPPORTED_NAV_VERSION: u32 = 16;
pub const SUPPORTED_NAV_SUBVERSION: u32 = 0;

const NUM_DIRECTIONS: usize = 4;
const NUM_LADDER_DIRECTIONS: usize = 2;
const HIDING_SPOT_BYTES: usize = 4 + 12 + 1;
const ENCOUNTER_HEAD_BYTES: usize = 4 + 1 + 4 + 1 + 1;
const ENCOUNTER_SPOT_BYTES: usize = 4 + 1;
const VISIBLE_AREA_BYTES: usize = 4 + 1;
const LADDER_BYTES: usize = 4 + 4 + 12 + 12 + 4 + 4 + 20;
const EARLIEST_TIMES_BYTES: usize = 8;
const LIGHT_INTENSITY_BYTES: usize = 16;

/// One Source navigation mesh polygon area (`CNavArea`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavArea {
    pub id: u32,
    pub nw: [f32; 3],
    pub se: [f32; 3],
    pub ne_z: f32,
    pub sw_z: f32,
    pub connections: Vec<u32>,
    pub attributes: u32,
    pub ladder_connections: Vec<u32>,
}

impl NavArea {
    pub(crate) fn bounds_xy(&self) -> (f64, f64, f64, f64) {
        (
            f64::from(self.nw[0].min(self.se[0])),
            f64::from(self.nw[1].min(self.se[1])),
            f64::from(self.nw[0].max(self.se[0])),
            f64::from(self.nw[1].max(self.se[1])),
        )
    }

    pub(crate) fn contains_xy(&self, x: f64, y: f64) -> bool {
        let (min_x, min_y, max_x, max_y) = self.bounds_xy();
        x >= min_x && x <= max_x && y >= min_y && y <= max_y
    }

    pub(crate) fn height_at(&self, x: f64, y: f64) -> f64 {
        let (min_x, min_y, max_x, max_y) = self.bounds_xy();
        let (w, d) = (max_x - min_x, max_y - min_y);
        let u = if w > 0.0 {
            ((x - min_x) / w).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v = if d > 0.0 {
            ((y - min_y) / d).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (1.0 - u) * (1.0 - v) * f64::from(self.nw[2])
            + u * (1.0 - v) * f64::from(self.ne_z)
            + u * v * f64::from(self.se[2])
            + (1.0 - u) * v * f64::from(self.sw_z)
    }

    pub(crate) fn center(&self) -> [f64; 3] {
        let (min_x, min_y, max_x, max_y) = self.bounds_xy();
        let cz = (f64::from(self.nw[2])
            + f64::from(self.se[2])
            + f64::from(self.ne_z)
            + f64::from(self.sw_z))
            * 0.25;
        [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5, cz]
    }
}

/// Parsed Source `.nav` file (format version 16, subversion 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavMesh {
    pub version: u32,
    pub subversion: u32,
    pub is_analyzed: bool,
    pub areas: Vec<NavArea>,
    pub ladder_count: usize,
}

/// Parse a Source `.nav` file (v16, sub0) strictly to EOF from raw bytes.
pub fn read_nav_bytes(data: &[u8]) -> Result<NavMesh, AssetError> {
    let mut c = Cursor { data, pos: 0 };
    let magic = c.take_u32()?;
    if magic != NAV_MAGIC {
        return Err(AssetError::InvalidFormat(format!(
            "nav bad magic {magic:#010x} (expected {NAV_MAGIC:#010x})"
        )));
    }
    let version = c.take_u32()?;
    if version != SUPPORTED_NAV_VERSION {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported nav version {version} (expected {SUPPORTED_NAV_VERSION})"
        )));
    }
    let subversion = c.take_u32()?;
    if subversion != SUPPORTED_NAV_SUBVERSION {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported nav subversion {subversion} (expected {SUPPORTED_NAV_SUBVERSION})"
        )));
    }
    c.skip(4)?; // bspSize
    let is_analyzed = c.take_u8()? != 0;
    let place_count = c.take_u16()? as usize;
    for _ in 0..place_count {
        let len = c.take_u16()? as usize;
        c.skip(len)?;
    }
    c.skip(1)?; // hasUnnamedAreas
    let area_count = c.take_u32()? as usize;
    let mut areas = Vec::with_capacity(area_count.min(65_536));
    for _ in 0..area_count {
        areas.push(read_area(&mut c)?);
    }
    let ladder_count = c.take_u32()? as usize;
    for _ in 0..ladder_count {
        c.skip(LADDER_BYTES)?;
    }
    if c.pos != data.len() {
        return Err(AssetError::InvalidFormat(format!(
            "nav trailing bytes: stopped at {} of {}",
            c.pos,
            data.len()
        )));
    }
    let mesh = NavMesh {
        version,
        subversion,
        is_analyzed,
        areas,
        ladder_count,
    };
    validate_nav_mesh(&mesh)?;
    Ok(mesh)
}

/// Read and strictly validate a Source `.nav` file from disk.
pub fn read_nav_file(path: &Path) -> Result<NavMesh, AssetError> {
    read_nav_bytes(&fs::read(path)?)
}

fn read_area(c: &mut Cursor<'_>) -> Result<NavArea, AssetError> {
    let id = c.take_u32()?;
    let attributes = c.take_u32()?;
    let nw = [c.take_f32()?, c.take_f32()?, c.take_f32()?];
    let se = [c.take_f32()?, c.take_f32()?, c.take_f32()?];
    let ne_z = c.take_f32()?;
    let sw_z = c.take_f32()?;
    let mut connections = Vec::new();
    for _ in 0..NUM_DIRECTIONS {
        let n = c.take_u32()? as usize;
        for _ in 0..n {
            connections.push(c.take_u32()?);
        }
    }
    let hiding_count = c.take_u8()? as usize;
    c.skip(hiding_count.saturating_mul(HIDING_SPOT_BYTES))?;
    let encounter_count = c.take_u32()? as usize;
    for _ in 0..encounter_count {
        c.skip(ENCOUNTER_HEAD_BYTES - 1)?;
        let spot_count = c.take_u8()? as usize;
        c.skip(spot_count.saturating_mul(ENCOUNTER_SPOT_BYTES))?;
    }
    c.skip(2)?; // place id
    let mut ladder_connections = Vec::new();
    for _ in 0..NUM_LADDER_DIRECTIONS {
        let n = c.take_u32()? as usize;
        for _ in 0..n {
            ladder_connections.push(c.take_u32()?);
        }
    }
    c.skip(EARLIEST_TIMES_BYTES + LIGHT_INTENSITY_BYTES)?;
    let vis_count = c.take_u32()? as usize;
    c.skip(vis_count.saturating_mul(VISIBLE_AREA_BYTES))?;
    c.skip(4)?; // inheritVisibilityFrom
    Ok(NavArea {
        id,
        nw,
        se,
        ne_z,
        sw_z,
        connections,
        attributes,
        ladder_connections,
    })
}

fn validate_nav_mesh(mesh: &NavMesh) -> Result<(), AssetError> {
    let mut ids = BTreeSet::new();
    for area in &mesh.areas {
        if !ids.insert(area.id) {
            return Err(AssetError::InvalidFormat(format!(
                "nav duplicate area id {}",
                area.id
            )));
        }
    }
    for area in &mesh.areas {
        for target in area.connections.iter().chain(&area.ladder_connections) {
            if !ids.contains(target) {
                return Err(AssetError::InvalidFormat(format!(
                    "nav area {} links to unknown area {target}",
                    area.id
                )));
            }
        }
    }
    Ok(())
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn slice(&mut self, len: usize) -> Result<&'a [u8], AssetError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| AssetError::InvalidFormat("nav offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(AssetError::InvalidFormat(format!(
                "nav truncated at byte {} (needed {len}, len {})",
                self.pos,
                self.data.len()
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn skip(&mut self, len: usize) -> Result<(), AssetError> {
        let _ = self.slice(len)?;
        Ok(())
    }
    fn take_u8(&mut self) -> Result<u8, AssetError> {
        Ok(self.slice(1)?[0])
    }
    fn take_u16(&mut self) -> Result<u16, AssetError> {
        let b = self.slice(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn take_u32(&mut self) -> Result<u32, AssetError> {
        let b = self.slice(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn take_f32(&mut self) -> Result<f32, AssetError> {
        let b = self.slice(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}
